# Azure Integration Module
"""
Azure cloud service integrations for the churn prediction pipeline.

Modules:
    - blob_storage: Azure Blob Storage client
    - sql_database: Azure SQL Database integration
    - ml_workspace: Azure ML Workspace connection
"""

from .blob_storage import AzureBlobStorage
from .sql_database import AzureSQLDatabase
from .ml_workspace import AzureMLWorkspace

__all__ = ['AzureBlobStorage', 'AzureSQLDatabase', 'AzureMLWorkspace']
