"""
Electricity Domain Configuration
================================
Subscriber payment default prediction for Ministry of Electricity.

وزارة الكهرباء - المشتركين اللي توقفوا عن الدفع
"""

import pandas as pd
import numpy as np
from typing import Dict, List
from .base import DomainConfig, Feature, FeatureType


class ElectricityDomain(DomainConfig):
    """
    Electricity subscriber payment default prediction domain.
    
    Entity: Subscriber (المشترك)
    Churn: Payment default / Service disconnection (توقف عن الدفع)
    
    Features:
    - Monthly consumption
    - Payment history
    - Meter type
    - Geographic location
    """
    
    def __init__(self):
        super().__init__()
        
        # Domain identification
        self.domain_id = "electricity"
        self.domain_name = "Ministry of Electricity"
        self.domain_name_ar = "وزارة الكهرباء"
        
        # Entity information
        self.entity_name = "Subscriber"
        self.entity_name_ar = "المشترك"
        self.entity_id_field = "subscriber_id"
        
        # Churn definition
        self.churn_label = "default"
        self.churn_name = "Payment Default"
        self.churn_name_ar = "توقف عن الدفع"
        self.churn_description = "Subscriber stops paying or gets disconnected"
        self.churn_description_ar = "المشترك يتوقف عن الدفع أو يتم قطع الخدمة"
        
        # Theme - Electricity yellow/black
        self.primary_color = "#eab308"
        self.secondary_color = "#1f2937"
        self.accent_color = "#dc2626"
        self.icon = "⚡"
        
        # Features
        self.features = [
            Feature("monthly_consumption_kwh", "Monthly Consumption (kWh)", "الاستهلاك الشهري (ك.و.س)", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("average_bill", "Average Bill (EGP)", "متوسط الفاتورة (جنيه)", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("outstanding_balance", "Outstanding Balance (EGP)", "الرصيد المستحق (جنيه)", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("payment_delays_count", "Payment Delays Count", "عدد تأخيرات الدفع", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("days_overdue", "Days Overdue", "أيام التأخير", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("meter_type", "Meter Type", "نوع العداد", 
                   FeatureType.CATEGORICAL, categories=["Traditional", "Prepaid", "Smart"]),
            Feature("subscription_type", "Subscription Type", "نوع الاشتراك", 
                   FeatureType.CATEGORICAL, categories=["Residential", "Commercial", "Industrial"]),
            Feature("consumption_trend", "Consumption Trend", "اتجاه الاستهلاك", 
                   FeatureType.CATEGORICAL, categories=["Increasing", "Stable", "Decreasing", "Irregular"]),
            Feature("property_type", "Property Type", "نوع العقار", 
                   FeatureType.CATEGORICAL, categories=["Owned", "Rented", "Commercial"]),
            Feature("governorate", "Governorate", "المحافظة", 
                   FeatureType.CATEGORICAL, categories=["Cairo", "Alexandria", "Giza", "Aswan", "Luxor", "Other"]),
            Feature("years_as_customer", "Years as Customer", "سنوات كعميل", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("complaints_count", "Complaints Count", "عدد الشكاوى", 
                   FeatureType.NUMERIC, min_value=0),
        ]
    
    @property
    def feature_columns(self) -> List[str]:
        return [f.name for f in self.features]
    
    def get_sample_data(self, n_samples: int = 100) -> pd.DataFrame:
        """Generate sample electricity subscriber data."""
        np.random.seed(42)
        
        data = {
            'subscriber_id': [f'ELEC_{i:07d}' for i in range(n_samples)],
            'monthly_consumption_kwh': np.random.exponential(300, n_samples).round(1),
            'average_bill': np.random.exponential(200, n_samples).round(2),
            'outstanding_balance': np.maximum(0, np.random.normal(100, 200, n_samples)).round(2),
            'payment_delays_count': np.random.poisson(1, n_samples),
            'days_overdue': np.maximum(0, np.random.exponential(15, n_samples)).astype(int),
            'meter_type': np.random.choice(['Traditional', 'Prepaid', 'Smart'], n_samples, p=[0.6, 0.25, 0.15]),
            'subscription_type': np.random.choice(['Residential', 'Commercial', 'Industrial'], n_samples, p=[0.8, 0.15, 0.05]),
            'consumption_trend': np.random.choice(['Increasing', 'Stable', 'Decreasing', 'Irregular'], n_samples, p=[0.25, 0.4, 0.2, 0.15]),
            'property_type': np.random.choice(['Owned', 'Rented', 'Commercial'], n_samples, p=[0.5, 0.35, 0.15]),
            'governorate': np.random.choice(['Cairo', 'Alexandria', 'Giza', 'Aswan', 'Luxor', 'Other'], n_samples),
            'years_as_customer': np.random.exponential(8, n_samples).round(1),
            'complaints_count': np.random.poisson(1, n_samples),
        }
        
        df = pd.DataFrame(data)
        
        # Generate default based on features
        default_prob = (
            0.3 * (df['days_overdue'] > 30).astype(int) +
            0.25 * (df['payment_delays_count'] > 3).astype(int) +
            0.15 * (df['outstanding_balance'] > 500).astype(int) +
            0.1 * (df['consumption_trend'] == 'Irregular').astype(int) +
            0.1 * (df['consumption_trend'] == 'Decreasing').astype(int) +
            0.05 * (df['property_type'] == 'Rented').astype(int) +
            0.05 * (df['years_as_customer'] < 1).astype(int)
        )
        df['default'] = (np.random.random(n_samples) < default_prob).astype(int)
        
        return df
    
    def get_recommendations(self, risk_level: str, probability: float) -> List[Dict[str, str]]:
        """Get recommendations for at-risk subscribers."""
        recommendations = {
            "high": [
                {"title": "Payment Arrangement", "title_ar": "ترتيب الدفع",
                 "desc": "Contact to arrange payment plan immediately",
                 "desc_ar": "التواصل لترتيب خطة دفع فوراً"},
                {"title": "Disconnection Warning", "title_ar": "تحذير القطع",
                 "desc": "Send formal disconnection warning notice",
                 "desc_ar": "إرسال إشعار رسمي بتحذير القطع"},
                {"title": "Site Visit", "title_ar": "زيارة ميدانية",
                 "desc": "Schedule meter inspection visit",
                 "desc_ar": "تحديد موعد زيارة فحص العداد"},
                {"title": "Financial Hardship Program", "title_ar": "برنامج الأعباء المالية",
                 "desc": "Offer enrollment in hardship assistance program",
                 "desc_ar": "عرض التسجيل في برنامج المساعدة للأعباء المالية"},
            ],
            "medium": [
                {"title": "Payment Reminder", "title_ar": "تذكير بالدفع",
                 "desc": "Send SMS payment reminder with balance details",
                 "desc_ar": "إرسال تذكير بالدفع مع تفاصيل الرصيد"},
                {"title": "Prepaid Option", "title_ar": "خيار الدفع المسبق",
                 "desc": "Offer switch to prepaid meter system",
                 "desc_ar": "عرض التحويل لنظام العداد مسبوق الدفع"},
                {"title": "Usage Analysis", "title_ar": "تحليل الاستخدام",
                 "desc": "Provide consumption analysis and saving tips",
                 "desc_ar": "تقديم تحليل الاستهلاك ونصائح التوفير"},
            ],
            "low": [
                {"title": "Regular Monitoring", "title_ar": "متابعة منتظمة",
                 "desc": "Continue standard billing and monitoring",
                 "desc_ar": "الاستمرار في الفوترة والمتابعة المعتادة"},
                {"title": "Energy Tips", "title_ar": "نصائح الطاقة",
                 "desc": "Send energy saving tips newsletter",
                 "desc_ar": "إرسال نشرة نصائح توفير الطاقة"},
            ]
        }
        return recommendations.get(risk_level, [])
