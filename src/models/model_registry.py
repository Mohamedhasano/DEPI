"""
Model Registry Module
=====================
Version control and management for trained models.
"""

import os
import json
import shutil
from datetime import datetime
from typing import Dict, Any, Optional, List
import pandas as pd
import joblib


class ModelRegistry:
    """
    Local model registry for version control.
    
    Features:
        - Model versioning
        - Model comparison
        - Rollback capabilities
        - Metadata tracking
    """
    
    def __init__(self, registry_dir: Optional[str] = None):
        """
        Initialize model registry.
        
        Args:
            registry_dir: Directory for model storage
        """
        if registry_dir is None:
            self.registry_dir = os.path.join(
                os.path.dirname(__file__), '..', '..', 'data', 'models'
            )
        else:
            self.registry_dir = registry_dir
        
        os.makedirs(self.registry_dir, exist_ok=True)
        
        self.index_file = os.path.join(self.registry_dir, 'registry_index.json')
        self.index = self._load_index()
    
    def _load_index(self) -> Dict[str, Any]:
        """Load registry index from file."""
        if os.path.exists(self.index_file):
            with open(self.index_file, 'r') as f:
                return json.load(f)
        return {'models': [], 'active_version': None}
    
    def _save_index(self) -> None:
        """Save registry index to file."""
        with open(self.index_file, 'w') as f:
            json.dump(self.index, f, indent=2)
    
    def register_model(self, model_path: str, 
                       model_name: str = 'churn_model',
                       metrics: Optional[Dict[str, float]] = None,
                       tags: Optional[Dict[str, str]] = None,
                       description: Optional[str] = None) -> str:
        """
        Register a new model version.
        
        Args:
            model_path: Path to model file
            model_name: Name for the model
            metrics: Model performance metrics
            tags: Optional tags
            description: Model description
            
        Returns:
            Version identifier
        """
        # Generate version
        version = datetime.now().strftime('%Y%m%d_%H%M%S')
        version_dir = os.path.join(self.registry_dir, model_name, version)
        os.makedirs(version_dir, exist_ok=True)
        
        # Copy model file
        model_filename = os.path.basename(model_path)
        dest_path = os.path.join(version_dir, model_filename)
        shutil.copy2(model_path, dest_path)
        
        # Create metadata
        metadata = {
            'version': version,
            'model_name': model_name,
            'model_path': dest_path,
            'original_path': model_path,
            'registered_at': datetime.now().isoformat(),
            'metrics': metrics or {},
            'tags': tags or {},
            'description': description or f"Model registered at {datetime.now()}",
            'is_active': False
        }
        
        # Save metadata
        metadata_path = os.path.join(version_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Update index
        self.index['models'].append({
            'version': version,
            'model_name': model_name,
            'registered_at': metadata['registered_at'],
            'metrics': metrics or {}
        })
        self._save_index()
        
        print(f"Registered model: {model_name} v{version}")
        return version
    
    def set_active(self, model_name: str, version: str) -> bool:
        """
        Set a model version as active (production).
        
        Args:
            model_name: Name of the model
            version: Version to activate
            
        Returns:
            Success status
        """
        version_dir = os.path.join(self.registry_dir, model_name, version)
        metadata_path = os.path.join(version_dir, 'metadata.json')
        
        if not os.path.exists(metadata_path):
            print(f"Version not found: {model_name} v{version}")
            return False
        
        # Update active version
        self.index['active_version'] = {
            'model_name': model_name,
            'version': version
        }
        self._save_index()
        
        # Update metadata
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        metadata['is_active'] = True
        metadata['activated_at'] = datetime.now().isoformat()
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Create symlink to active model
        active_link = os.path.join(self.registry_dir, model_name, 'active')
        if os.path.exists(active_link):
            os.remove(active_link)
        
        # On Windows, copy instead of symlink
        active_dir = os.path.join(self.registry_dir, model_name, 'active_version')
        if os.path.exists(active_dir):
            shutil.rmtree(active_dir)
        shutil.copytree(version_dir, active_dir)
        
        print(f"Set active: {model_name} v{version}")
        return True
    
    def get_active_model(self, model_name: str = 'churn_model') -> Optional[Any]:
        """
        Load the active model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Loaded model or None
        """
        active_dir = os.path.join(self.registry_dir, model_name, 'active_version')
        
        if not os.path.exists(active_dir):
            print(f"No active model for: {model_name}")
            return None
        
        # Find model file
        for filename in os.listdir(active_dir):
            if filename.endswith('.joblib'):
                model_path = os.path.join(active_dir, filename)
                return joblib.load(model_path)
        
        return None
    
    def get_model(self, model_name: str, version: str) -> Optional[Any]:
        """
        Load a specific model version.
        
        Args:
            model_name: Name of the model
            version: Version to load
            
        Returns:
            Loaded model or None
        """
        version_dir = os.path.join(self.registry_dir, model_name, version)
        
        if not os.path.exists(version_dir):
            print(f"Version not found: {model_name} v{version}")
            return None
        
        # Find model file
        for filename in os.listdir(version_dir):
            if filename.endswith('.joblib'):
                model_path = os.path.join(version_dir, filename)
                return joblib.load(model_path)
        
        return None
    
    def list_versions(self, model_name: str = 'churn_model') -> List[Dict[str, Any]]:
        """
        List all versions of a model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            List of version info dictionaries
        """
        versions = []
        
        model_dir = os.path.join(self.registry_dir, model_name)
        if not os.path.exists(model_dir):
            return versions
        
        for version in os.listdir(model_dir):
            if version in ['active', 'active_version']:
                continue
            
            metadata_path = os.path.join(model_dir, version, 'metadata.json')
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                versions.append(metadata)
        
        return sorted(versions, key=lambda x: x['version'], reverse=True)
    
    def compare_versions(self, model_name: str,
                         version1: str, version2: str) -> pd.DataFrame:
        """
        Compare metrics between two model versions.
        
        Args:
            model_name: Name of the model
            version1: First version
            version2: Second version
            
        Returns:
            Comparison DataFrame
        """
        v1_dir = os.path.join(self.registry_dir, model_name, version1, 'metadata.json')
        v2_dir = os.path.join(self.registry_dir, model_name, version2, 'metadata.json')
        
        with open(v1_dir, 'r') as f:
            m1 = json.load(f)
        with open(v2_dir, 'r') as f:
            m2 = json.load(f)
        
        metrics1 = m1.get('metrics', {})
        metrics2 = m2.get('metrics', {})
        
        all_metrics = set(metrics1.keys()) | set(metrics2.keys())
        
        comparison = []
        for metric in all_metrics:
            v1_val = metrics1.get(metric, 'N/A')
            v2_val = metrics2.get(metric, 'N/A')
            
            if isinstance(v1_val, (int, float)) and isinstance(v2_val, (int, float)):
                diff = v2_val - v1_val
                comparison.append({
                    'metric': metric,
                    version1: v1_val,
                    version2: v2_val,
                    'difference': diff,
                    'improved': '✓' if diff > 0 else '✗' if diff < 0 else '='
                })
            else:
                comparison.append({
                    'metric': metric,
                    version1: v1_val,
                    version2: v2_val,
                    'difference': 'N/A',
                    'improved': 'N/A'
                })
        
        return pd.DataFrame(comparison)
    
    def rollback(self, model_name: str, version: str) -> bool:
        """
        Rollback to a previous model version.
        
        Args:
            model_name: Name of the model
            version: Version to rollback to
            
        Returns:
            Success status
        """
        print(f"Rolling back to: {model_name} v{version}")
        return self.set_active(model_name, version)
    
    def delete_version(self, model_name: str, version: str,
                       force: bool = False) -> bool:
        """
        Delete a model version.
        
        Args:
            model_name: Name of the model
            version: Version to delete
            force: Force delete even if active
            
        Returns:
            Success status
        """
        version_dir = os.path.join(self.registry_dir, model_name, version)
        
        if not os.path.exists(version_dir):
            print(f"Version not found: {model_name} v{version}")
            return False
        
        # Check if active
        active = self.index.get('active_version', {})
        if active.get('version') == version and active.get('model_name') == model_name:
            if not force:
                print(f"Cannot delete active version. Use force=True or set another version as active.")
                return False
        
        # Delete
        shutil.rmtree(version_dir)
        
        # Update index
        self.index['models'] = [
            m for m in self.index['models']
            if not (m['model_name'] == model_name and m['version'] == version)
        ]
        self._save_index()
        
        print(f"Deleted: {model_name} v{version}")
        return True


def main():
    """Demo model registry."""
    print("=" * 60)
    print("MODEL REGISTRY DEMO")
    print("=" * 60)
    
    registry = ModelRegistry()
    
    # List existing versions
    versions = registry.list_versions()
    
    if versions:
        print("\nRegistered versions:")
        for v in versions:
            status = " (active)" if v.get('is_active') else ""
            print(f"  - v{v['version']}{status}")
            if v.get('metrics'):
                for metric, value in v['metrics'].items():
                    if isinstance(value, float):
                        print(f"      {metric}: {value:.4f}")
    else:
        print("\nNo models registered yet.")
        print("Train a model and register it using:")
        print("  registry.register_model('path/to/model.joblib', metrics={'accuracy': 0.85})")


if __name__ == "__main__":
    main()
