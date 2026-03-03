"""
Health Domain Configuration
===========================
Patient treatment discontinuation prediction for Ministry of Health.

وزارة الصحة - توقف المواطنين عن متابعة علاجهم
"""

import pandas as pd
import numpy as np
from typing import Dict, List
from .base import DomainConfig, Feature, FeatureType


class HealthDomain(DomainConfig):
    """
    Health patient treatment discontinuation prediction domain.
    
    Entity: Patient (المريض)
    Churn: Treatment discontinuation (وقف المتابعة الطبية)
    
    Features:
    - Visit frequency
    - Medication adherence
    - Chronic condition type
    - Geographic location
    - Health status
    """
    
    def __init__(self):
        super().__init__()
        
        # Domain identification
        self.domain_id = "health"
        self.domain_name = "Ministry of Health"
        self.domain_name_ar = "وزارة الصحة"
        
        # Entity information
        self.entity_name = "Patient"
        self.entity_name_ar = "المريض"
        self.entity_id_field = "patient_id"
        
        # Churn definition
        self.churn_label = "discontinued"
        self.churn_name = "Treatment Discontinuation"
        self.churn_name_ar = "وقف المتابعة الطبية"
        self.churn_description = "Patient stops following treatment plan"
        self.churn_description_ar = "المريض يتوقف عن متابعة خطة العلاج"
        
        # Theme - Health green/red
        self.primary_color = "#10b981"
        self.secondary_color = "#ef4444"
        self.accent_color = "#3b82f6"
        self.icon = "🏥"
        
        # Features
        self.features = [
            Feature("visits_last_6months", "Visits (Last 6 Months)", "الزيارات (آخر 6 شهور)", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("days_since_last_visit", "Days Since Last Visit", "أيام منذ آخر زيارة", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("medication_adherence", "Medication Adherence (%)", "الالتزام بالأدوية (%)", 
                   FeatureType.NUMERIC, min_value=0, max_value=100),
            Feature("prescriptions_filled", "Prescriptions Filled", "الوصفات المصروفة", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("chronic_condition", "Chronic Condition", "المرض المزمن", 
                   FeatureType.CATEGORICAL, categories=["Diabetes", "Hypertension", "Heart Disease", "Asthma", "Other"]),
            Feature("condition_severity", "Condition Severity", "شدة الحالة", 
                   FeatureType.CATEGORICAL, categories=["Mild", "Moderate", "Severe"]),
            Feature("age", "Age", "العمر", 
                   FeatureType.NUMERIC, min_value=0, max_value=120),
            Feature("distance_to_clinic", "Distance to Clinic (km)", "المسافة للعيادة (كم)", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("insurance_status", "Insurance Status", "حالة التأمين", 
                   FeatureType.CATEGORICAL, categories=["Insured", "Uninsured", "Government"]),
            Feature("appointment_missed", "Missed Appointments", "المواعيد الفائتة", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("governorate", "Governorate", "المحافظة", 
                   FeatureType.CATEGORICAL, categories=["Cairo", "Alexandria", "Giza", "Aswan", "Luxor", "Other"]),
        ]
    
    @property
    def feature_columns(self) -> List[str]:
        return [f.name for f in self.features]
    
    def get_sample_data(self, n_samples: int = 100) -> pd.DataFrame:
        """Generate sample patient data."""
        np.random.seed(42)
        
        data = {
            'patient_id': [f'PAT_{i:06d}' for i in range(n_samples)],
            'visits_last_6months': np.random.poisson(4, n_samples),
            'days_since_last_visit': np.random.exponential(30, n_samples).astype(int),
            'medication_adherence': np.clip(np.random.normal(75, 20, n_samples), 0, 100).round(1),
            'prescriptions_filled': np.random.poisson(3, n_samples),
            'chronic_condition': np.random.choice(['Diabetes', 'Hypertension', 'Heart Disease', 'Asthma', 'Other'], n_samples),
            'condition_severity': np.random.choice(['Mild', 'Moderate', 'Severe'], n_samples, p=[0.4, 0.4, 0.2]),
            'age': np.random.normal(55, 15, n_samples).astype(int).clip(18, 90),
            'distance_to_clinic': np.random.exponential(5, n_samples).round(1),
            'insurance_status': np.random.choice(['Insured', 'Uninsured', 'Government'], n_samples, p=[0.4, 0.2, 0.4]),
            'appointment_missed': np.random.poisson(2, n_samples),
            'governorate': np.random.choice(['Cairo', 'Alexandria', 'Giza', 'Aswan', 'Luxor', 'Other'], n_samples),
        }
        
        df = pd.DataFrame(data)
        
        # Generate discontinuation based on features
        discontinue_prob = (
            0.25 * (df['days_since_last_visit'] > 60).astype(int) +
            0.2 * (df['medication_adherence'] < 50).astype(int) +
            0.15 * (df['appointment_missed'] > 3).astype(int) +
            0.15 * (df['insurance_status'] == 'Uninsured').astype(int) +
            0.1 * (df['distance_to_clinic'] > 15).astype(int) +
            0.1 * (df['condition_severity'] == 'Mild').astype(int) +
            0.05 * (df['visits_last_6months'] < 2).astype(int)
        )
        df['discontinued'] = (np.random.random(n_samples) < discontinue_prob).astype(int)
        
        return df
    
    def get_recommendations(self, risk_level: str, probability: float) -> List[Dict[str, str]]:
        """Get recommendations for at-risk patients."""
        recommendations = {
            "high": [
                {"title": "Immediate Follow-up", "title_ar": "متابعة فورية",
                 "desc": "Call patient within 24 hours to schedule visit",
                 "desc_ar": "الاتصال بالمريض خلال 24 ساعة لتحديد موعد زيارة"},
                {"title": "Home Visit", "title_ar": "زيارة منزلية",
                 "desc": "Dispatch community health worker for home visit",
                 "desc_ar": "إرسال عامل صحة مجتمعية لزيارة منزلية"},
                {"title": "Medication Delivery", "title_ar": "توصيل الأدوية",
                 "desc": "Arrange medication delivery to patient's home",
                 "desc_ar": "ترتيب توصيل الأدوية لمنزل المريض"},
                {"title": "Financial Assistance", "title_ar": "مساعدة مالية",
                 "desc": "Connect with social services for treatment costs",
                 "desc_ar": "الربط بالخدمات الاجتماعية لتغطية تكاليف العلاج"},
            ],
            "medium": [
                {"title": "Reminder Call", "title_ar": "مكالمة تذكير",
                 "desc": "Send appointment reminder and check-in call",
                 "desc_ar": "إرسال تذكير بالموعد ومكالمة للاطمئنان"},
                {"title": "Telemedicine Option", "title_ar": "خيار العلاج عن بعد",
                 "desc": "Offer telemedicine consultation alternative",
                 "desc_ar": "تقديم بديل الاستشارة الطبية عن بعد"},
                {"title": "Medication Review", "title_ar": "مراجعة الأدوية",
                 "desc": "Schedule medication review to simplify regimen",
                 "desc_ar": "تحديد موعد لمراجعة الأدوية وتبسيط النظام العلاجي"},
            ],
            "low": [
                {"title": "Regular Monitoring", "title_ar": "متابعة منتظمة",
                 "desc": "Continue standard follow-up schedule",
                 "desc_ar": "الاستمرار في جدول المتابعة المعتاد"},
                {"title": "Health Education", "title_ar": "التثقيف الصحي",
                 "desc": "Provide educational materials about condition",
                 "desc_ar": "توفير مواد تثقيفية عن الحالة الصحية"},
            ]
        }
        return recommendations.get(risk_level, [])
