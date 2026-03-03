"""
Base Domain Configuration
=========================
Abstract base class for domain-specific configurations.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Any
import pandas as pd


class FeatureType(Enum):
    """Feature data types."""
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    DATE = "date"
    TEXT = "text"


@dataclass
class Feature:
    """Feature definition for a domain."""
    name: str
    display_name: str
    display_name_ar: str  # Arabic name
    feature_type: FeatureType
    description: str = ""
    description_ar: str = ""
    required: bool = True
    default_value: Any = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    categories: Optional[List[str]] = None


@dataclass
class DomainConfig(ABC):
    """
    Base configuration for a prediction domain.
    
    Each domain (ministry) should implement this class with
    domain-specific configurations.
    """
    
    # Domain identification
    domain_id: str = ""
    domain_name: str = ""
    domain_name_ar: str = ""  # Arabic name
    
    # Entity information
    entity_name: str = ""  # e.g., "Customer", "Student", "Patient"
    entity_name_ar: str = ""
    entity_id_field: str = "id"
    
    # Churn definition
    churn_label: str = "churn"
    churn_name: str = ""  # e.g., "Churn", "Dropout", "Discontinuation"
    churn_name_ar: str = ""
    churn_description: str = ""
    churn_description_ar: str = ""
    
    # Theme colors
    primary_color: str = "#14b8a6"
    secondary_color: str = "#8b5cf6"
    accent_color: str = "#f97316"
    
    # Icon/emoji
    icon: str = "📊"
    
    # Features
    features: List[Feature] = field(default_factory=list)
    
    # Risk thresholds
    high_risk_threshold: float = 0.7
    medium_risk_threshold: float = 0.4
    
    @property
    @abstractmethod
    def feature_columns(self) -> List[str]:
        """Get list of feature column names for model input."""
        pass
    
    @abstractmethod
    def get_sample_data(self, n_samples: int = 100) -> pd.DataFrame:
        """Generate sample data for this domain."""
        pass
    
    @abstractmethod
    def get_recommendations(self, risk_level: str, probability: float) -> List[Dict[str, str]]:
        """Get domain-specific recommendations based on risk level."""
        pass
    
    def get_risk_level(self, probability: float) -> str:
        """Determine risk level from probability."""
        if probability >= self.high_risk_threshold:
            return "high"
        elif probability >= self.medium_risk_threshold:
            return "medium"
        return "low"
    
    def get_risk_color(self, risk_level: str) -> str:
        """Get color for risk level."""
        colors = {
            "high": "#ef4444",
            "medium": "#f59e0b",
            "low": "#10b981"
        }
        return colors.get(risk_level, "#64748b")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "domain_id": self.domain_id,
            "domain_name": self.domain_name,
            "domain_name_ar": self.domain_name_ar,
            "entity_name": self.entity_name,
            "entity_name_ar": self.entity_name_ar,
            "churn_name": self.churn_name,
            "churn_name_ar": self.churn_name_ar,
            "icon": self.icon,
            "primary_color": self.primary_color,
            "features": [f.name for f in self.features],
            "high_risk_threshold": self.high_risk_threshold,
            "medium_risk_threshold": self.medium_risk_threshold
        }
