"""
Power BI Data Export
====================
Export data in formats compatible with Power BI.
"""

import os
import json
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class ExportConfig:
    """Configuration for Power BI export."""
    output_dir: str = "exports/powerbi"
    include_predictions: bool = True
    include_features: bool = True
    include_trends: bool = True
    date_format: str = "%Y-%m-%d"
    datetime_format: str = "%Y-%m-%dT%H:%M:%S"


class PowerBIExporter:
    """
    Export data for Power BI consumption.
    
    Features:
        - Multiple export formats (CSV, JSON, Excel)
        - Data model generation
        - Incremental exports
        - Automatic refresh support
    """
    
    def __init__(self, config: Optional[ExportConfig] = None):
        self.config = config or ExportConfig()
        os.makedirs(self.config.output_dir, exist_ok=True)
        self._export_history: List[Dict[str, Any]] = []
    
    def export_predictions(
        self,
        predictions_df: pd.DataFrame,
        domain_id: str,
        format: str = "csv"
    ) -> str:
        """
        Export predictions data.
        
        Args:
            predictions_df: DataFrame with predictions
            domain_id: Domain identifier
            format: Export format (csv, json, xlsx)
            
        Returns:
            Path to exported file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{domain_id}_predictions_{timestamp}.{format}"
        filepath = os.path.join(self.config.output_dir, filename)
        
        # Add export metadata
        df = predictions_df.copy()
        df['export_timestamp'] = datetime.now().strftime(self.config.datetime_format)
        df['domain_id'] = domain_id
        
        if format == "csv":
            df.to_csv(filepath, index=False)
        elif format == "json":
            df.to_json(filepath, orient='records', date_format='iso')
        elif format == "xlsx":
            df.to_excel(filepath, index=False, engine='openpyxl')
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        self._export_history.append({
            'type': 'predictions',
            'domain': domain_id,
            'file': filepath,
            'rows': len(df),
            'timestamp': datetime.now().isoformat()
        })
        
        logger.info(f"Exported {len(df)} predictions to {filepath}")
        return filepath
    
    def export_risk_summary(
        self,
        domain_stats: Dict[str, Dict[str, Any]],
        format: str = "csv"
    ) -> str:
        """
        Export risk summary for all domains.
        
        Args:
            domain_stats: Dict of domain_id -> stats
            format: Export format
            
        Returns:
            Path to exported file
        """
        rows = []
        timestamp = datetime.now()
        
        for domain_id, stats in domain_stats.items():
            rows.append({
                'domain_id': domain_id,
                'total_entities': stats.get('total', 0),
                'high_risk_count': stats.get('high_risk', 0),
                'medium_risk_count': stats.get('medium_risk', 0),
                'low_risk_count': stats.get('low_risk', 0),
                'risk_rate': stats.get('risk_rate', 0),
                'avg_probability': stats.get('avg_probability', 0),
                'snapshot_date': timestamp.strftime(self.config.date_format),
                'snapshot_timestamp': timestamp.strftime(self.config.datetime_format)
            })
        
        df = pd.DataFrame(rows)
        
        filename = f"risk_summary_{timestamp.strftime('%Y%m%d_%H%M%S')}.{format}"
        filepath = os.path.join(self.config.output_dir, filename)
        
        if format == "csv":
            df.to_csv(filepath, index=False)
        elif format == "json":
            df.to_json(filepath, orient='records', date_format='iso')
        elif format == "xlsx":
            df.to_excel(filepath, index=False, engine='openpyxl')
        
        logger.info(f"Exported risk summary to {filepath}")
        return filepath
    
    def export_trend_data(
        self,
        trend_data: List[Dict[str, Any]],
        domain_id: str,
        format: str = "csv"
    ) -> str:
        """
        Export historical trend data.
        
        Args:
            trend_data: List of daily stats
            domain_id: Domain identifier
            format: Export format
            
        Returns:
            Path to exported file
        """
        df = pd.DataFrame(trend_data)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{domain_id}_trends_{timestamp}.{format}"
        filepath = os.path.join(self.config.output_dir, filename)
        
        if format == "csv":
            df.to_csv(filepath, index=False)
        elif format == "json":
            df.to_json(filepath, orient='records', date_format='iso')
        elif format == "xlsx":
            df.to_excel(filepath, index=False, engine='openpyxl')
        
        logger.info(f"Exported trend data to {filepath}")
        return filepath
    
    def export_feature_importance(
        self,
        importance_df: pd.DataFrame,
        domain_id: str,
        model_name: str = "default"
    ) -> str:
        """Export feature importance data."""
        df = importance_df.copy()
        df['domain_id'] = domain_id
        df['model_name'] = model_name
        df['export_date'] = datetime.now().strftime(self.config.date_format)
        
        filename = f"{domain_id}_feature_importance.csv"
        filepath = os.path.join(self.config.output_dir, filename)
        
        df.to_csv(filepath, index=False)
        
        logger.info(f"Exported feature importance to {filepath}")
        return filepath
    
    def generate_data_model(self, domains: List[str]) -> Dict[str, Any]:
        """
        Generate Power BI data model definition.
        
        Args:
            domains: List of domain IDs
            
        Returns:
            Data model definition
        """
        model = {
            "name": "DEPI Churn Intelligence",
            "tables": [
                {
                    "name": "Predictions",
                    "columns": [
                        {"name": "entity_id", "dataType": "string"},
                        {"name": "domain_id", "dataType": "string"},
                        {"name": "probability", "dataType": "double"},
                        {"name": "prediction", "dataType": "int64"},
                        {"name": "risk_level", "dataType": "string"},
                        {"name": "prediction_date", "dataType": "dateTime"},
                        {"name": "export_timestamp", "dataType": "dateTime"}
                    ]
                },
                {
                    "name": "RiskSummary",
                    "columns": [
                        {"name": "domain_id", "dataType": "string"},
                        {"name": "total_entities", "dataType": "int64"},
                        {"name": "high_risk_count", "dataType": "int64"},
                        {"name": "medium_risk_count", "dataType": "int64"},
                        {"name": "low_risk_count", "dataType": "int64"},
                        {"name": "risk_rate", "dataType": "double"},
                        {"name": "snapshot_date", "dataType": "date"}
                    ]
                },
                {
                    "name": "Domains",
                    "columns": [
                        {"name": "domain_id", "dataType": "string"},
                        {"name": "domain_name", "dataType": "string"},
                        {"name": "domain_name_ar", "dataType": "string"},
                        {"name": "entity_type", "dataType": "string"},
                        {"name": "icon", "dataType": "string"}
                    ]
                },
                {
                    "name": "Trends",
                    "columns": [
                        {"name": "domain_id", "dataType": "string"},
                        {"name": "date", "dataType": "date"},
                        {"name": "total_predictions", "dataType": "int64"},
                        {"name": "high_risk_count", "dataType": "int64"},
                        {"name": "risk_rate", "dataType": "double"}
                    ]
                },
                {
                    "name": "FeatureImportance",
                    "columns": [
                        {"name": "domain_id", "dataType": "string"},
                        {"name": "feature_name", "dataType": "string"},
                        {"name": "importance", "dataType": "double"},
                        {"name": "rank", "dataType": "int64"}
                    ]
                }
            ],
            "relationships": [
                {
                    "fromTable": "Predictions",
                    "fromColumn": "domain_id",
                    "toTable": "Domains",
                    "toColumn": "domain_id"
                },
                {
                    "fromTable": "RiskSummary",
                    "fromColumn": "domain_id",
                    "toTable": "Domains",
                    "toColumn": "domain_id"
                },
                {
                    "fromTable": "Trends",
                    "fromColumn": "domain_id",
                    "toTable": "Domains",
                    "toColumn": "domain_id"
                },
                {
                    "fromTable": "FeatureImportance",
                    "fromColumn": "domain_id",
                    "toTable": "Domains",
                    "toColumn": "domain_id"
                }
            ],
            "measures": [
                {
                    "name": "Total At Risk",
                    "expression": "SUMX(RiskSummary, [high_risk_count] + [medium_risk_count])"
                },
                {
                    "name": "Average Risk Rate",
                    "expression": "AVERAGE(RiskSummary[risk_rate])"
                },
                {
                    "name": "Risk Rate Trend",
                    "expression": "CALCULATE(AVERAGE(Trends[risk_rate]), LASTDATE(Trends[date]))"
                }
            ]
        }
        
        # Save model definition
        filepath = os.path.join(self.config.output_dir, "data_model.json")
        with open(filepath, 'w') as f:
            json.dump(model, f, indent=2)
        
        logger.info(f"Generated data model: {filepath}")
        return model
    
    def create_refresh_config(self, api_base_url: str) -> Dict[str, Any]:
        """
        Create Power BI refresh configuration.
        
        Args:
            api_base_url: Base URL for the API
            
        Returns:
            Refresh configuration
        """
        config = {
            "name": "DEPI Churn Intelligence",
            "dataSourceSettings": [
                {
                    "name": "Predictions API",
                    "connectionString": f"{api_base_url}/odata/predictions",
                    "type": "OData"
                },
                {
                    "name": "Summary API",
                    "connectionString": f"{api_base_url}/odata/summary",
                    "type": "OData"
                }
            ],
            "refreshSchedule": {
                "enabled": True,
                "refreshFrequency": "Daily",
                "timeZone": "UTC",
                "times": ["06:00", "12:00", "18:00"]
            },
            "notifyOption": "MailOnFailure"
        }
        
        filepath = os.path.join(self.config.output_dir, "refresh_config.json")
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=2)
        
        return config
    
    def get_export_history(self) -> List[Dict[str, Any]]:
        """Get export history."""
        return self._export_history
    
    def cleanup_old_exports(self, days: int = 7):
        """Remove export files older than specified days."""
        cutoff = datetime.now() - timedelta(days=days)
        removed = 0
        
        for filename in os.listdir(self.config.output_dir):
            filepath = os.path.join(self.config.output_dir, filename)
            if os.path.isfile(filepath):
                mtime = datetime.fromtimestamp(os.path.getmtime(filepath))
                if mtime < cutoff:
                    os.remove(filepath)
                    removed += 1
        
        logger.info(f"Cleaned up {removed} old export files")
        return removed
