"""
Generate Sample Data for All Domains
====================================
Creates realistic sample datasets for all supported domains.
"""

import os
import sys

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.domains import (
    TelecomDomain,
    EducationDomain,
    HealthDomain,
    SupplyDomain,
    ElectricityDomain
)


def generate_all_datasets(n_samples: int = 500):
    """Generate sample datasets for all domains."""
    
    # Output directory
    output_dir = os.path.join(PROJECT_ROOT, 'data', 'raw')
    os.makedirs(output_dir, exist_ok=True)
    
    domains = [
        ('telecom_customers', TelecomDomain()),
        ('education_students', EducationDomain()),
        ('health_patients', HealthDomain()),
        ('supply_citizens', SupplyDomain()),
        ('electricity_subscribers', ElectricityDomain()),
    ]
    
    print("=" * 60)
    print("Generating Multi-Domain Sample Data")
    print("=" * 60)
    
    for filename, domain in domains:
        print(f"\n[*] Generating {domain.domain_name} data...")
        print(f"    Entity: {domain.entity_name}")
        print(f"    Churn: {domain.churn_name}")
        
        # Generate data
        df = domain.get_sample_data(n_samples)
        
        # Save to CSV
        output_path = os.path.join(output_dir, f'{filename}.csv')
        df.to_csv(output_path, index=False)
        
        # Print statistics
        churn_col = domain.churn_label
        churn_rate = df[churn_col].mean() * 100
        
        print(f"   Samples: {len(df)}")
        print(f"   {domain.churn_name} Rate: {churn_rate:.1f}%")
        print(f"   Features: {len(domain.features)}")
        print(f"   Saved: {output_path}")
    
    print("\n" + "=" * 60)
    print("[OK] All datasets generated successfully!")
    print("=" * 60)


if __name__ == "__main__":
    generate_all_datasets(500)
