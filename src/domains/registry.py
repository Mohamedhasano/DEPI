"""
Domain Registry
===============
Central registry for all supported domains.
"""

from typing import Dict, List, Optional, Type
from .base import DomainConfig


class DomainRegistry:
    """
    Registry for domain configurations.
    
    Provides a central place to register and retrieve
    domain-specific configurations.
    """
    
    _domains: Dict[str, DomainConfig] = {}
    _default_domain: str = "telecom"
    
    @classmethod
    def register(cls, domain: DomainConfig) -> None:
        """Register a domain configuration."""
        cls._domains[domain.domain_id] = domain
    
    @classmethod
    def get(cls, domain_id: str) -> Optional[DomainConfig]:
        """Get a domain configuration by ID."""
        return cls._domains.get(domain_id)
    
    @classmethod
    def get_default(cls) -> DomainConfig:
        """Get the default domain configuration."""
        return cls._domains.get(cls._default_domain)
    
    @classmethod
    def set_default(cls, domain_id: str) -> None:
        """Set the default domain."""
        if domain_id in cls._domains:
            cls._default_domain = domain_id
    
    @classmethod
    def list_all(cls) -> List[DomainConfig]:
        """List all registered domains."""
        return list(cls._domains.values())
    
    @classmethod
    def list_ids(cls) -> List[str]:
        """List all registered domain IDs."""
        return list(cls._domains.keys())
    
    @classmethod
    def exists(cls, domain_id: str) -> bool:
        """Check if a domain exists."""
        return domain_id in cls._domains
    
    @classmethod
    def clear(cls) -> None:
        """Clear all registered domains."""
        cls._domains.clear()


def get_domain(domain_id: str) -> Optional[DomainConfig]:
    """
    Get a domain configuration by ID.
    
    Args:
        domain_id: Domain identifier (e.g., 'telecom', 'education')
        
    Returns:
        DomainConfig instance or None if not found
    """
    return DomainRegistry.get(domain_id)


def list_domains() -> List[Dict]:
    """
    List all available domains.
    
    Returns:
        List of domain information dictionaries
    """
    return [
        {
            "id": d.domain_id,
            "name": d.domain_name,
            "name_ar": d.domain_name_ar,
            "entity": d.entity_name,
            "entity_ar": d.entity_name_ar,
            "icon": d.icon,
            "color": d.primary_color
        }
        for d in DomainRegistry.list_all()
    ]


def register_all_domains():
    """Register all available domains."""
    from .telecom import TelecomDomain
    from .education import EducationDomain
    from .health import HealthDomain
    from .supply import SupplyDomain
    from .electricity import ElectricityDomain
    
    DomainRegistry.register(TelecomDomain())
    DomainRegistry.register(EducationDomain())
    DomainRegistry.register(HealthDomain())
    DomainRegistry.register(SupplyDomain())
    DomainRegistry.register(ElectricityDomain())


# Auto-register domains on import
register_all_domains()
