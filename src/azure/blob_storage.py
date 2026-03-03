"""
Azure Blob Storage Integration
==============================
Client for storing and retrieving data from Azure Blob Storage.
"""

import os
import json
from datetime import datetime
from typing import Optional, List, Dict, Any, BinaryIO
import pandas as pd
from io import BytesIO, StringIO

try:
    from azure.storage.blob import BlobServiceClient, BlobClient, ContainerClient
    from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError
    AZURE_AVAILABLE = True
except ImportError:
    AZURE_AVAILABLE = False
    print("Azure SDK not installed. Install with: pip install azure-storage-blob")


class AzureBlobStorage:
    """
    Azure Blob Storage client for churn prediction data.
    
    Features:
        - Upload/download datasets
        - Store model artifacts
        - Manage prediction results
    """
    
    def __init__(self, connection_string: Optional[str] = None,
                 account_name: Optional[str] = None,
                 account_key: Optional[str] = None):
        """
        Initialize Azure Blob Storage client.
        
        Args:
            connection_string: Azure storage connection string
            account_name: Storage account name (alternative to connection string)
            account_key: Storage account key
        """
        if not AZURE_AVAILABLE:
            raise ImportError("Azure SDK not installed. Run: pip install azure-storage-blob")
        
        # Get credentials from environment if not provided
        self.connection_string = connection_string or os.getenv('AZURE_STORAGE_CONNECTION_STRING')
        
        if self.connection_string:
            self.blob_service_client = BlobServiceClient.from_connection_string(
                self.connection_string
            )
        elif account_name and account_key:
            account_url = f"https://{account_name}.blob.core.windows.net"
            self.blob_service_client = BlobServiceClient(
                account_url=account_url,
                credential=account_key
            )
        else:
            raise ValueError(
                "Provide either connection_string or both account_name and account_key"
            )
        
        # Default containers
        self.containers = {
            'raw_data': 'churn-raw-data',
            'processed_data': 'churn-processed-data',
            'models': 'churn-models',
            'predictions': 'churn-predictions',
            'logs': 'churn-logs'
        }
    
    def create_containers(self) -> Dict[str, bool]:
        """
        Create all required containers if they don't exist.
        
        Returns:
            Dictionary with container names and creation status
        """
        results = {}
        
        for purpose, container_name in self.containers.items():
            try:
                self.blob_service_client.create_container(container_name)
                results[purpose] = True
                print(f"Created container: {container_name}")
            except ResourceExistsError:
                results[purpose] = False
                print(f"Container exists: {container_name}")
        
        return results
    
    def upload_dataframe(self, df: pd.DataFrame, container_type: str,
                         blob_name: str, format: str = 'csv') -> str:
        """
        Upload a pandas DataFrame to blob storage.
        
        Args:
            df: DataFrame to upload
            container_type: Type of container (raw_data, processed_data, etc.)
            blob_name: Name of the blob
            format: File format ('csv' or 'parquet')
            
        Returns:
            Blob URL
        """
        container_name = self.containers.get(container_type, container_type)
        container_client = self.blob_service_client.get_container_client(container_name)
        
        if format == 'csv':
            data = df.to_csv(index=False)
            blob_name = blob_name if blob_name.endswith('.csv') else f"{blob_name}.csv"
            content_type = 'text/csv'
        elif format == 'parquet':
            buffer = BytesIO()
            df.to_parquet(buffer, index=False)
            data = buffer.getvalue()
            blob_name = blob_name if blob_name.endswith('.parquet') else f"{blob_name}.parquet"
            content_type = 'application/octet-stream'
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        blob_client = container_client.get_blob_client(blob_name)
        blob_client.upload_blob(data, overwrite=True, content_type=content_type)
        
        print(f"Uploaded {blob_name} to {container_name}")
        return blob_client.url
    
    def download_dataframe(self, container_type: str, blob_name: str,
                           format: str = 'csv') -> pd.DataFrame:
        """
        Download a DataFrame from blob storage.
        
        Args:
            container_type: Type of container
            blob_name: Name of the blob
            format: File format
            
        Returns:
            Downloaded DataFrame
        """
        container_name = self.containers.get(container_type, container_type)
        blob_client = self.blob_service_client.get_blob_client(
            container=container_name,
            blob=blob_name
        )
        
        data = blob_client.download_blob().readall()
        
        if format == 'csv':
            return pd.read_csv(StringIO(data.decode('utf-8')))
        elif format == 'parquet':
            return pd.read_parquet(BytesIO(data))
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def upload_model(self, model_path: str, model_name: str,
                     metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Upload a trained model to blob storage.
        
        Args:
            model_path: Local path to model file
            model_name: Name for the model in storage
            metadata: Optional model metadata
            
        Returns:
            Blob URL
        """
        container_client = self.blob_service_client.get_container_client(
            self.containers['models']
        )
        
        # Upload model file
        with open(model_path, 'rb') as f:
            blob_client = container_client.get_blob_client(model_name)
            blob_client.upload_blob(f, overwrite=True)
        
        # Upload metadata if provided
        if metadata:
            metadata['uploaded_at'] = datetime.now().isoformat()
            metadata_blob = f"{model_name}.metadata.json"
            metadata_client = container_client.get_blob_client(metadata_blob)
            metadata_client.upload_blob(
                json.dumps(metadata, indent=2),
                overwrite=True,
                content_type='application/json'
            )
        
        print(f"Uploaded model: {model_name}")
        return blob_client.url
    
    def download_model(self, model_name: str, local_path: str) -> str:
        """
        Download a model from blob storage.
        
        Args:
            model_name: Name of the model in storage
            local_path: Local path to save the model
            
        Returns:
            Local file path
        """
        blob_client = self.blob_service_client.get_blob_client(
            container=self.containers['models'],
            blob=model_name
        )
        
        with open(local_path, 'wb') as f:
            data = blob_client.download_blob().readall()
            f.write(data)
        
        print(f"Downloaded model to: {local_path}")
        return local_path
    
    def save_predictions(self, predictions: List[Dict[str, Any]],
                         batch_id: Optional[str] = None) -> str:
        """
        Save prediction results to blob storage.
        
        Args:
            predictions: List of prediction dictionaries
            batch_id: Optional batch identifier
            
        Returns:
            Blob URL
        """
        if batch_id is None:
            batch_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        blob_name = f"predictions_{batch_id}.json"
        
        container_client = self.blob_service_client.get_container_client(
            self.containers['predictions']
        )
        
        blob_client = container_client.get_blob_client(blob_name)
        blob_client.upload_blob(
            json.dumps(predictions, indent=2),
            overwrite=True,
            content_type='application/json'
        )
        
        print(f"Saved predictions: {blob_name}")
        return blob_client.url
    
    def list_blobs(self, container_type: str, 
                   prefix: Optional[str] = None) -> List[str]:
        """
        List blobs in a container.
        
        Args:
            container_type: Type of container
            prefix: Optional prefix filter
            
        Returns:
            List of blob names
        """
        container_name = self.containers.get(container_type, container_type)
        container_client = self.blob_service_client.get_container_client(container_name)
        
        blobs = container_client.list_blobs(name_starts_with=prefix)
        return [blob.name for blob in blobs]
    
    def delete_blob(self, container_type: str, blob_name: str) -> bool:
        """
        Delete a blob from storage.
        
        Args:
            container_type: Type of container
            blob_name: Name of the blob
            
        Returns:
            True if deleted successfully
        """
        try:
            container_name = self.containers.get(container_type, container_type)
            blob_client = self.blob_service_client.get_blob_client(
                container=container_name,
                blob=blob_name
            )
            blob_client.delete_blob()
            print(f"Deleted: {blob_name}")
            return True
        except ResourceNotFoundError:
            print(f"Blob not found: {blob_name}")
            return False


# Factory function for easy initialization
def get_blob_storage() -> AzureBlobStorage:
    """
    Get Azure Blob Storage client from environment variables.
    
    Required environment variables:
        - AZURE_STORAGE_CONNECTION_STRING
        or
        - AZURE_STORAGE_ACCOUNT_NAME
        - AZURE_STORAGE_ACCOUNT_KEY
    """
    connection_string = os.getenv('AZURE_STORAGE_CONNECTION_STRING')
    
    if connection_string:
        return AzureBlobStorage(connection_string=connection_string)
    
    account_name = os.getenv('AZURE_STORAGE_ACCOUNT_NAME')
    account_key = os.getenv('AZURE_STORAGE_ACCOUNT_KEY')
    
    if account_name and account_key:
        return AzureBlobStorage(account_name=account_name, account_key=account_key)
    
    raise ValueError(
        "Azure storage credentials not found in environment variables. "
        "Set AZURE_STORAGE_CONNECTION_STRING or AZURE_STORAGE_ACCOUNT_NAME and AZURE_STORAGE_ACCOUNT_KEY"
    )


if __name__ == "__main__":
    print("Azure Blob Storage Module")
    print("=" * 40)
    print("To use this module, set environment variables:")
    print("  AZURE_STORAGE_CONNECTION_STRING")
    print("  or")
    print("  AZURE_STORAGE_ACCOUNT_NAME")
    print("  AZURE_STORAGE_ACCOUNT_KEY")
