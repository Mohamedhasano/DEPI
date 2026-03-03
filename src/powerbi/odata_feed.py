"""
OData Feed Service
==================
OData-compatible endpoint for Power BI integration.
"""

import os
import json
import pandas as pd
from typing import Dict, List, Any, Optional
from datetime import datetime, date
from dataclasses import dataclass
import logging
from urllib.parse import parse_qs, urlencode

logger = logging.getLogger(__name__)


@dataclass
class ODataQueryParams:
    """Parsed OData query parameters."""
    select: Optional[List[str]] = None
    filter: Optional[str] = None
    orderby: Optional[str] = None
    top: Optional[int] = None
    skip: Optional[int] = None
    count: bool = False
    expand: Optional[str] = None


class ODataService:
    """
    OData-compatible service for Power BI data feeds.
    
    Implements a subset of OData v4 specification for 
    Power BI integration.
    """
    
    def __init__(self, base_url: str = "/odata"):
        self.base_url = base_url
        self._data_sources: Dict[str, callable] = {}
        self._metadata = self._build_metadata()
    
    def register_data_source(self, name: str, data_provider: callable):
        """
        Register a data source provider.
        
        Args:
            name: Entity set name
            data_provider: Callable that returns pd.DataFrame
        """
        self._data_sources[name] = data_provider
        logger.info(f"Registered OData source: {name}")
    
    def _build_metadata(self) -> Dict[str, Any]:
        """Build OData metadata document."""
        return {
            "@odata.context": f"{self.base_url}/$metadata",
            "value": [
                {
                    "name": "Predictions",
                    "kind": "EntitySet",
                    "url": "Predictions"
                },
                {
                    "name": "Domains",
                    "kind": "EntitySet",
                    "url": "Domains"
                },
                {
                    "name": "RiskSummary",
                    "kind": "EntitySet",
                    "url": "RiskSummary"
                },
                {
                    "name": "Trends",
                    "kind": "EntitySet",
                    "url": "Trends"
                },
                {
                    "name": "Alerts",
                    "kind": "EntitySet",
                    "url": "Alerts"
                }
            ]
        }
    
    def parse_query_params(self, query_string: str) -> ODataQueryParams:
        """
        Parse OData query parameters.
        
        Args:
            query_string: URL query string
            
        Returns:
            Parsed parameters
        """
        params = parse_qs(query_string)
        
        parsed = ODataQueryParams()
        
        if '$select' in params:
            parsed.select = params['$select'][0].split(',')
        
        if '$filter' in params:
            parsed.filter = params['$filter'][0]
        
        if '$orderby' in params:
            parsed.orderby = params['$orderby'][0]
        
        if '$top' in params:
            parsed.top = int(params['$top'][0])
        
        if '$skip' in params:
            parsed.skip = int(params['$skip'][0])
        
        if '$count' in params:
            parsed.count = params['$count'][0].lower() == 'true'
        
        if '$expand' in params:
            parsed.expand = params['$expand'][0]
        
        return parsed
    
    def apply_filter(self, df: pd.DataFrame, filter_str: str) -> pd.DataFrame:
        """
        Apply OData filter to DataFrame.
        
        Supports basic comparisons: eq, ne, gt, lt, ge, le, contains
        """
        if not filter_str:
            return df
        
        # Simple filter parsing (limited OData support)
        try:
            # Handle 'eq' (equals)
            if ' eq ' in filter_str:
                parts = filter_str.split(' eq ')
                column = parts[0].strip()
                value = parts[1].strip().strip("'")
                
                if column in df.columns:
                    return df[df[column] == value]
            
            # Handle 'ne' (not equals)
            elif ' ne ' in filter_str:
                parts = filter_str.split(' ne ')
                column = parts[0].strip()
                value = parts[1].strip().strip("'")
                
                if column in df.columns:
                    return df[df[column] != value]
            
            # Handle 'gt' (greater than)
            elif ' gt ' in filter_str:
                parts = filter_str.split(' gt ')
                column = parts[0].strip()
                value = float(parts[1].strip())
                
                if column in df.columns:
                    return df[df[column] > value]
            
            # Handle 'lt' (less than)
            elif ' lt ' in filter_str:
                parts = filter_str.split(' lt ')
                column = parts[0].strip()
                value = float(parts[1].strip())
                
                if column in df.columns:
                    return df[df[column] < value]
            
            # Handle 'ge' (greater or equal)
            elif ' ge ' in filter_str:
                parts = filter_str.split(' ge ')
                column = parts[0].strip()
                value = float(parts[1].strip())
                
                if column in df.columns:
                    return df[df[column] >= value]
            
            # Handle 'le' (less or equal)
            elif ' le ' in filter_str:
                parts = filter_str.split(' le ')
                column = parts[0].strip()
                value = float(parts[1].strip())
                
                if column in df.columns:
                    return df[df[column] <= value]
            
            # Handle 'contains'
            elif 'contains(' in filter_str:
                import re
                match = re.search(r'contains\((\w+),\s*[\'"]([^\'"]+)[\'"]\)', filter_str)
                if match:
                    column = match.group(1)
                    value = match.group(2)
                    if column in df.columns:
                        return df[df[column].astype(str).str.contains(value, case=False)]
        
        except Exception as e:
            logger.warning(f"Failed to apply filter '{filter_str}': {e}")
        
        return df
    
    def apply_orderby(self, df: pd.DataFrame, orderby_str: str) -> pd.DataFrame:
        """Apply OData orderby to DataFrame."""
        if not orderby_str:
            return df
        
        try:
            parts = orderby_str.split(' ')
            column = parts[0]
            ascending = len(parts) < 2 or parts[1].lower() != 'desc'
            
            if column in df.columns:
                return df.sort_values(by=column, ascending=ascending)
        
        except Exception as e:
            logger.warning(f"Failed to apply orderby '{orderby_str}': {e}")
        
        return df
    
    def query(
        self,
        entity_set: str,
        params: ODataQueryParams
    ) -> Dict[str, Any]:
        """
        Execute an OData query.
        
        Args:
            entity_set: Name of the entity set
            params: Query parameters
            
        Returns:
            OData-formatted response
        """
        if entity_set not in self._data_sources:
            return {
                "error": {
                    "code": "NotFound",
                    "message": f"Entity set '{entity_set}' not found"
                }
            }
        
        # Get data from provider
        try:
            df = self._data_sources[entity_set]()
        except Exception as e:
            logger.error(f"Failed to get data for {entity_set}: {e}")
            return {
                "error": {
                    "code": "InternalError",
                    "message": str(e)
                }
            }
        
        # Apply filter
        if params.filter:
            df = self.apply_filter(df, params.filter)
        
        # Get total count before pagination
        total_count = len(df)
        
        # Apply orderby
        if params.orderby:
            df = self.apply_orderby(df, params.orderby)
        
        # Apply select
        if params.select:
            valid_cols = [c for c in params.select if c in df.columns]
            if valid_cols:
                df = df[valid_cols]
        
        # Apply pagination
        if params.skip:
            df = df.iloc[params.skip:]
        
        if params.top:
            df = df.head(params.top)
        
        # Convert to OData format
        result = {
            "@odata.context": f"{self.base_url}/$metadata#{entity_set}",
            "value": self._df_to_odata(df)
        }
        
        if params.count:
            result["@odata.count"] = total_count
        
        return result
    
    def _df_to_odata(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Convert DataFrame to OData-compatible format."""
        records = df.to_dict(orient='records')
        
        # Convert datetime objects to ISO format
        for record in records:
            for key, value in record.items():
                if isinstance(value, (datetime, date)):
                    record[key] = value.isoformat()
                elif pd.isna(value):
                    record[key] = None
        
        return records
    
    def get_metadata(self) -> str:
        """Get OData service metadata in EDMX format."""
        edmx = '''<?xml version="1.0" encoding="utf-8"?>
<edmx:Edmx Version="4.0" xmlns:edmx="http://docs.oasis-open.org/odata/ns/edmx">
    <edmx:DataServices>
        <Schema Namespace="DEPI.ChurnIntelligence" xmlns="http://docs.oasis-open.org/odata/ns/edm">
            <EntityType Name="Prediction">
                <Key>
                    <PropertyRef Name="id"/>
                </Key>
                <Property Name="id" Type="Edm.String" Nullable="false"/>
                <Property Name="entity_id" Type="Edm.String"/>
                <Property Name="domain_id" Type="Edm.String"/>
                <Property Name="probability" Type="Edm.Double"/>
                <Property Name="prediction" Type="Edm.Int32"/>
                <Property Name="risk_level" Type="Edm.String"/>
                <Property Name="prediction_date" Type="Edm.DateTimeOffset"/>
            </EntityType>
            
            <EntityType Name="Domain">
                <Key>
                    <PropertyRef Name="domain_id"/>
                </Key>
                <Property Name="domain_id" Type="Edm.String" Nullable="false"/>
                <Property Name="name" Type="Edm.String"/>
                <Property Name="name_ar" Type="Edm.String"/>
                <Property Name="entity_type" Type="Edm.String"/>
                <Property Name="icon" Type="Edm.String"/>
            </EntityType>
            
            <EntityType Name="RiskSummary">
                <Key>
                    <PropertyRef Name="id"/>
                </Key>
                <Property Name="id" Type="Edm.String" Nullable="false"/>
                <Property Name="domain_id" Type="Edm.String"/>
                <Property Name="total_entities" Type="Edm.Int32"/>
                <Property Name="high_risk_count" Type="Edm.Int32"/>
                <Property Name="medium_risk_count" Type="Edm.Int32"/>
                <Property Name="low_risk_count" Type="Edm.Int32"/>
                <Property Name="risk_rate" Type="Edm.Double"/>
                <Property Name="snapshot_date" Type="Edm.Date"/>
            </EntityType>
            
            <EntityType Name="Trend">
                <Key>
                    <PropertyRef Name="id"/>
                </Key>
                <Property Name="id" Type="Edm.String" Nullable="false"/>
                <Property Name="domain_id" Type="Edm.String"/>
                <Property Name="date" Type="Edm.Date"/>
                <Property Name="total_predictions" Type="Edm.Int32"/>
                <Property Name="high_risk_count" Type="Edm.Int32"/>
                <Property Name="risk_rate" Type="Edm.Double"/>
            </EntityType>
            
            <EntityType Name="Alert">
                <Key>
                    <PropertyRef Name="id"/>
                </Key>
                <Property Name="id" Type="Edm.String" Nullable="false"/>
                <Property Name="rule_name" Type="Edm.String"/>
                <Property Name="domain_id" Type="Edm.String"/>
                <Property Name="priority" Type="Edm.String"/>
                <Property Name="message" Type="Edm.String"/>
                <Property Name="triggered_at" Type="Edm.DateTimeOffset"/>
            </EntityType>
            
            <EntityContainer Name="DEPIContainer">
                <EntitySet Name="Predictions" EntityType="DEPI.ChurnIntelligence.Prediction"/>
                <EntitySet Name="Domains" EntityType="DEPI.ChurnIntelligence.Domain"/>
                <EntitySet Name="RiskSummary" EntityType="DEPI.ChurnIntelligence.RiskSummary"/>
                <EntitySet Name="Trends" EntityType="DEPI.ChurnIntelligence.Trend"/>
                <EntitySet Name="Alerts" EntityType="DEPI.ChurnIntelligence.Alert"/>
            </EntityContainer>
        </Schema>
    </edmx:DataServices>
</edmx:Edmx>'''
        return edmx
    
    def get_service_document(self) -> Dict[str, Any]:
        """Get OData service document."""
        return self._metadata


# FastAPI router for OData endpoints
def create_odata_router():
    """Create FastAPI router for OData endpoints."""
    from fastapi import APIRouter, Request, Response
    
    router = APIRouter(prefix="/odata", tags=["OData"])
    odata_service = ODataService()
    
    @router.get("/")
    async def get_service_document():
        """Get OData service document."""
        return odata_service.get_service_document()
    
    @router.get("/$metadata")
    async def get_metadata():
        """Get OData metadata document."""
        return Response(
            content=odata_service.get_metadata(),
            media_type="application/xml"
        )
    
    @router.get("/{entity_set}")
    async def query_entity_set(entity_set: str, request: Request):
        """Query an entity set."""
        params = odata_service.parse_query_params(str(request.query_params))
        return odata_service.query(entity_set, params)
    
    return router, odata_service
