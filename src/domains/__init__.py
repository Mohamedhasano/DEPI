"""
Multi-Domain Churn Prediction Platform
======================================
Supports multiple government ministries with domain-specific
datasets, features, and dashboards.

Supported Domains:
- Telecom: Customer churn prediction
- Education: Student dropout prediction
- Health: Treatment discontinuation prediction
- Supply: Subsidy card inactivity prediction
- Electricity: Payment default prediction
"""

from .base import DomainConfig, Feature, FeatureType
from .registry import DomainRegistry, get_domain, list_domains
from .telecom import TelecomDomain
from .education import EducationDomain
from .health import HealthDomain
from .supply import SupplyDomain
from .electricity import ElectricityDomain

__all__ = [
    'DomainConfig',
    'Feature',
    'FeatureType',
    'DomainRegistry',
    'get_domain',
    'list_domains',
    'TelecomDomain',
    'EducationDomain',
    'HealthDomain',
    'SupplyDomain',
    'ElectricityDomain'
]
