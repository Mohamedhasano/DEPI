"""
Domain-Specific API Routes
==========================
Multi-domain API endpoints for different government ministries.
"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np
import os
import sys

# Add project path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.domains import get_domain, list_domains, DomainRegistry

router = APIRouter(prefix="/domains", tags=["Multi-Domain"])


# ============================================================
# Response Models
# ============================================================

class DomainInfo(BaseModel):
    """Domain information response."""
    id: str
    name: str
    name_ar: str
    entity: str
    entity_ar: str
    churn_name: str
    churn_name_ar: str
    icon: str
    color: str
    features: List[str]


class DomainPredictionRequest(BaseModel):
    """Domain-specific prediction request."""
    entity_id: str
    features: Dict[str, Any]


class DomainPredictionResponse(BaseModel):
    """Domain-specific prediction response."""
    domain_id: str
    entity_id: str
    probability: float
    risk_level: str
    risk_color: str
    prediction: int
    prediction_label: str
    prediction_label_ar: str
    recommendations: List[Dict[str, str]]


class DomainAnalyticsResponse(BaseModel):
    """Domain analytics response."""
    domain_id: str
    domain_name: str
    total_entities: int
    churn_count: int
    churn_rate: float
    risk_distribution: Dict[str, int]
    feature_stats: Dict[str, Dict[str, float]]


# ============================================================
# Domain Endpoints
# ============================================================

@router.get("/", response_model=List[Dict])
async def get_all_domains():
    """
    Get list of all available domains.
    
    Returns information about supported government ministries:
    - Telecom: Customer churn
    - Education: Student dropout
    - Health: Treatment discontinuation
    - Supply: Subsidy card inactivity
    - Electricity: Payment default
    """
    return list_domains()


@router.get("/{domain_id}", response_model=DomainInfo)
async def get_domain_info(domain_id: str):
    """
    Get detailed information about a specific domain.
    
    Args:
        domain_id: Domain identifier (telecom, education, health, supply, electricity)
    """
    domain = get_domain(domain_id)
    
    if not domain:
        raise HTTPException(
            status_code=404,
            detail=f"Domain '{domain_id}' not found. Available domains: {DomainRegistry.list_ids()}"
        )
    
    return DomainInfo(
        id=domain.domain_id,
        name=domain.domain_name,
        name_ar=domain.domain_name_ar,
        entity=domain.entity_name,
        entity_ar=domain.entity_name_ar,
        churn_name=domain.churn_name,
        churn_name_ar=domain.churn_name_ar,
        icon=domain.icon,
        color=domain.primary_color,
        features=[f.name for f in domain.features]
    )


@router.post("/{domain_id}/predict", response_model=DomainPredictionResponse)
async def predict_for_domain(domain_id: str, request: DomainPredictionRequest):
    """
    Make a prediction for a specific domain.
    
    Args:
        domain_id: Domain identifier
        request: Entity features for prediction
        
    Returns:
        Prediction result with risk level and recommendations
    """
    domain = get_domain(domain_id)
    
    if not domain:
        raise HTTPException(
            status_code=404,
            detail=f"Domain '{domain_id}' not found"
        )
    
    # Simulate prediction (in production, use actual trained model)
    # Calculate risk based on feature values
    features = request.features
    
    # Simple heuristic-based prediction for demo
    risk_score = 0.0
    feature_count = 0
    
    for feature in domain.features:
        if feature.name in features:
            value = features[feature.name]
            feature_count += 1
            
            # Higher values for negative indicators increase risk
            if feature.name in ['complaints_count', 'payment_delays', 'absence_days', 
                               'failed_subjects', 'days_overdue', 'appointment_missed']:
                if isinstance(value, (int, float)) and value > 2:
                    risk_score += 0.15
            
            # Lower values for positive indicators increase risk
            if feature.name in ['satisfaction_score', 'attendance_rate', 'gpa', 
                               'medication_adherence', 'quota_utilization']:
                if isinstance(value, (int, float)):
                    if feature.name == 'satisfaction_score' and value < 2.5:
                        risk_score += 0.2
                    elif feature.name == 'attendance_rate' and value < 70:
                        risk_score += 0.2
                    elif feature.name == 'gpa' and value < 2.0:
                        risk_score += 0.2
    
    # Add some randomness
    risk_score = min(1.0, max(0.0, risk_score + np.random.uniform(-0.1, 0.1)))
    
    # Determine risk level
    risk_level = domain.get_risk_level(risk_score)
    risk_color = domain.get_risk_color(risk_level)
    prediction = 1 if risk_score >= 0.5 else 0
    
    # Get recommendations
    recommendations = domain.get_recommendations(risk_level, risk_score)
    
    return DomainPredictionResponse(
        domain_id=domain_id,
        entity_id=request.entity_id,
        probability=round(risk_score, 4),
        risk_level=risk_level,
        risk_color=risk_color,
        prediction=prediction,
        prediction_label=domain.churn_name if prediction else f"No {domain.churn_name}",
        prediction_label_ar=domain.churn_name_ar if prediction else f"لا {domain.churn_name_ar}",
        recommendations=recommendations
    )


@router.get("/{domain_id}/analytics", response_model=DomainAnalyticsResponse)
async def get_domain_analytics(
    domain_id: str,
    limit: int = Query(default=500, ge=10, le=10000)
):
    """
    Get analytics for a specific domain.
    
    Args:
        domain_id: Domain identifier
        limit: Maximum number of records to analyze
        
    Returns:
        Domain analytics including statistics and distributions
    """
    domain = get_domain(domain_id)
    
    if not domain:
        raise HTTPException(
            status_code=404,
            detail=f"Domain '{domain_id}' not found"
        )
    
    # Load or generate data
    data_files = {
        'telecom': 'telecom_customers.csv',
        'education': 'education_students.csv',
        'health': 'health_patients.csv',
        'supply': 'supply_citizens.csv',
        'electricity': 'electricity_subscribers.csv'
    }
    
    filename = data_files.get(domain_id)
    filepath = os.path.join(PROJECT_ROOT, 'data', 'raw', filename) if filename else None
    
    if filepath and os.path.exists(filepath):
        df = pd.read_csv(filepath).head(limit)
    else:
        df = domain.get_sample_data(limit)
    
    churn_col = domain.churn_label
    
    # Calculate analytics
    total = len(df)
    churn_count = int(df[churn_col].sum()) if churn_col in df.columns else 0
    churn_rate = churn_count / total if total > 0 else 0
    
    # Risk distribution (simulated)
    if churn_col in df.columns:
        high_risk = len(df[df[churn_col] == 1])
        low_risk = len(df[df[churn_col] == 0])
        medium_risk = int(total * 0.2)  # Simulated
    else:
        high_risk = int(total * 0.15)
        medium_risk = int(total * 0.25)
        low_risk = total - high_risk - medium_risk
    
    # Feature statistics
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude_cols = [churn_col, domain.entity_id_field]
    feature_cols = [c for c in numeric_cols if c not in exclude_cols][:5]
    
    feature_stats = {}
    for col in feature_cols:
        feature_stats[col] = {
            'mean': round(float(df[col].mean()), 2),
            'std': round(float(df[col].std()), 2),
            'min': round(float(df[col].min()), 2),
            'max': round(float(df[col].max()), 2)
        }
    
    return DomainAnalyticsResponse(
        domain_id=domain_id,
        domain_name=domain.domain_name,
        total_entities=total,
        churn_count=churn_count,
        churn_rate=round(churn_rate, 4),
        risk_distribution={
            'high': high_risk,
            'medium': medium_risk,
            'low': low_risk
        },
        feature_stats=feature_stats
    )


@router.get("/{domain_id}/sample-data")
async def get_sample_data(
    domain_id: str,
    n_samples: int = Query(default=10, ge=1, le=100)
):
    """
    Get sample data for a domain.
    
    Args:
        domain_id: Domain identifier
        n_samples: Number of samples to return
        
    Returns:
        Sample records for the domain
    """
    domain = get_domain(domain_id)
    
    if not domain:
        raise HTTPException(
            status_code=404,
            detail=f"Domain '{domain_id}' not found"
        )
    
    df = domain.get_sample_data(n_samples)
    
    return {
        "domain_id": domain_id,
        "domain_name": domain.domain_name,
        "entity": domain.entity_name,
        "samples": df.to_dict(orient='records')
    }


@router.get("/{domain_id}/recommendations/{risk_level}")
async def get_recommendations(domain_id: str, risk_level: str):
    """
    Get recommendations for a specific risk level.
    
    Args:
        domain_id: Domain identifier
        risk_level: Risk level (high, medium, low)
        
    Returns:
        List of recommendations in English and Arabic
    """
    domain = get_domain(domain_id)
    
    if not domain:
        raise HTTPException(
            status_code=404,
            detail=f"Domain '{domain_id}' not found"
        )
    
    if risk_level not in ['high', 'medium', 'low']:
        raise HTTPException(
            status_code=400,
            detail="Risk level must be one of: high, medium, low"
        )
    
    recommendations = domain.get_recommendations(risk_level, 0.5)
    
    return {
        "domain_id": domain_id,
        "risk_level": risk_level,
        "recommendations": recommendations
    }
