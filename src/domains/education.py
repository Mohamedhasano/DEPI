"""
Education Domain Configuration
==============================
Student dropout prediction for Ministry of Education.

وزارة التعليم - تسرب الطلاب من التعليم
"""

import pandas as pd
import numpy as np
from typing import Dict, List
from .base import DomainConfig, Feature, FeatureType


class EducationDomain(DomainConfig):
    """
    Education student dropout prediction domain.
    
    Entity: Student (الطالب)
    Churn: School dropout (ترك المدرسة)
    
    Features:
    - Attendance rate
    - Grades/GPA
    - Social status
    - Family income level
    - Geographic region
    """
    
    def __init__(self):
        super().__init__()
        
        # Domain identification
        self.domain_id = "education"
        self.domain_name = "Ministry of Education"
        self.domain_name_ar = "وزارة التعليم"
        
        # Entity information
        self.entity_name = "Student"
        self.entity_name_ar = "الطالب"
        self.entity_id_field = "student_id"
        
        # Churn definition
        self.churn_label = "dropout"
        self.churn_name = "Dropout"
        self.churn_name_ar = "تسرب من التعليم"
        self.churn_description = "Student leaves school before completion"
        self.churn_description_ar = "الطالب يترك المدرسة قبل إكمال التعليم"
        
        # Theme - Education blue
        self.primary_color = "#3b82f6"
        self.secondary_color = "#6366f1"
        self.accent_color = "#f59e0b"
        self.icon = "🎓"
        
        # Features
        self.features = [
            Feature("attendance_rate", "Attendance Rate (%)", "نسبة الحضور (%)", 
                   FeatureType.NUMERIC, min_value=0, max_value=100),
            Feature("gpa", "GPA", "المعدل التراكمي", 
                   FeatureType.NUMERIC, min_value=0, max_value=4),
            Feature("absence_days", "Absence Days", "أيام الغياب", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("failed_subjects", "Failed Subjects", "المواد الراسب فيها", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("family_income", "Family Income Level", "مستوى دخل الأسرة", 
                   FeatureType.CATEGORICAL, categories=["Low", "Medium", "High"]),
            Feature("parent_education", "Parent Education", "تعليم الوالدين", 
                   FeatureType.CATEGORICAL, categories=["None", "Primary", "Secondary", "University"]),
            Feature("distance_to_school", "Distance to School (km)", "المسافة للمدرسة (كم)", 
                   FeatureType.NUMERIC, min_value=0),
            Feature("has_internet", "Has Internet Access", "لديه إنترنت", 
                   FeatureType.BOOLEAN),
            Feature("social_status", "Social Status", "الحالة الاجتماعية", 
                   FeatureType.CATEGORICAL, categories=["Stable", "Divorced", "Orphan", "Single Parent"]),
            Feature("grade_level", "Grade Level", "الصف الدراسي", 
                   FeatureType.NUMERIC, min_value=1, max_value=12),
            Feature("governorate", "Governorate", "المحافظة", 
                   FeatureType.CATEGORICAL, categories=["Cairo", "Alexandria", "Giza", "Aswan", "Luxor", "Other"]),
            Feature("school_type", "School Type", "نوع المدرسة", 
                   FeatureType.CATEGORICAL, categories=["Public", "Private", "Azhari"]),
        ]
    
    @property
    def feature_columns(self) -> List[str]:
        return [f.name for f in self.features]
    
    def get_sample_data(self, n_samples: int = 100) -> pd.DataFrame:
        """Generate sample student data."""
        np.random.seed(42)
        
        data = {
            'student_id': [f'STU_{i:05d}' for i in range(n_samples)],
            'attendance_rate': np.clip(np.random.normal(85, 15, n_samples), 0, 100).round(1),
            'gpa': np.clip(np.random.normal(2.5, 0.8, n_samples), 0, 4).round(2),
            'absence_days': np.random.poisson(10, n_samples),
            'failed_subjects': np.random.poisson(1, n_samples),
            'family_income': np.random.choice(['Low', 'Medium', 'High'], n_samples, p=[0.4, 0.4, 0.2]),
            'parent_education': np.random.choice(['None', 'Primary', 'Secondary', 'University'], n_samples, p=[0.15, 0.25, 0.35, 0.25]),
            'distance_to_school': np.random.exponential(3, n_samples).round(1),
            'has_internet': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
            'social_status': np.random.choice(['Stable', 'Divorced', 'Orphan', 'Single Parent'], n_samples, p=[0.7, 0.15, 0.05, 0.1]),
            'grade_level': np.random.randint(1, 13, n_samples),
            'governorate': np.random.choice(['Cairo', 'Alexandria', 'Giza', 'Aswan', 'Luxor', 'Other'], n_samples),
            'school_type': np.random.choice(['Public', 'Private', 'Azhari'], n_samples, p=[0.7, 0.2, 0.1]),
        }
        
        df = pd.DataFrame(data)
        
        # Generate dropout based on features
        dropout_prob = (
            0.25 * (df['attendance_rate'] < 70).astype(int) +
            0.2 * (df['gpa'] < 1.5).astype(int) +
            0.15 * (df['failed_subjects'] > 2).astype(int) +
            0.15 * (df['family_income'] == 'Low').astype(int) +
            0.1 * (df['distance_to_school'] > 10).astype(int) +
            0.1 * (df['has_internet'] == 0).astype(int) +
            0.05 * (df['social_status'] != 'Stable').astype(int)
        )
        df['dropout'] = (np.random.random(n_samples) < dropout_prob).astype(int)
        
        return df
    
    def get_recommendations(self, risk_level: str, probability: float) -> List[Dict[str, str]]:
        """Get recommendations for at-risk students."""
        recommendations = {
            "high": [
                {"title": "Urgent Intervention", "title_ar": "تدخل عاجل",
                 "desc": "Assign social worker to visit family immediately",
                 "desc_ar": "تعيين أخصائي اجتماعي لزيارة الأسرة فوراً"},
                {"title": "Financial Support", "title_ar": "دعم مالي",
                 "desc": "Enroll in scholarship or financial aid program",
                 "desc_ar": "التسجيل في برنامج منح دراسية أو دعم مالي"},
                {"title": "Academic Tutoring", "title_ar": "دروس تقوية",
                 "desc": "Provide free tutoring for struggling subjects",
                 "desc_ar": "توفير دروس تقوية مجانية للمواد الضعيفة"},
                {"title": "Transportation", "title_ar": "المواصلات",
                 "desc": "Provide school bus service if distance is issue",
                 "desc_ar": "توفير خدمة باص المدرسة إذا كانت المسافة مشكلة"},
            ],
            "medium": [
                {"title": "Parent Meeting", "title_ar": "اجتماع مع الوالدين",
                 "desc": "Schedule meeting with parents to discuss progress",
                 "desc_ar": "تحديد موعد اجتماع مع الوالدين لمناقشة التقدم"},
                {"title": "Peer Support", "title_ar": "دعم الأقران",
                 "desc": "Pair with high-performing study buddy",
                 "desc_ar": "ربط الطالب بزميل متفوق للدراسة معاً"},
                {"title": "Extracurricular", "title_ar": "أنشطة إضافية",
                 "desc": "Encourage participation in school activities",
                 "desc_ar": "تشجيع المشاركة في الأنشطة المدرسية"},
            ],
            "low": [
                {"title": "Regular Monitoring", "title_ar": "متابعة منتظمة",
                 "desc": "Continue standard progress monitoring",
                 "desc_ar": "الاستمرار في متابعة التقدم المعتاد"},
                {"title": "Positive Reinforcement", "title_ar": "تعزيز إيجابي",
                 "desc": "Recognize achievements and good attendance",
                 "desc_ar": "تقدير الإنجازات والحضور الجيد"},
            ]
        }
        return recommendations.get(risk_level, [])
