"""
Azure ML Workspace Integration
==============================
Client for Azure Machine Learning service integration.
"""

import os
import json
from datetime import datetime
from typing import Optional, Dict, Any, List
import pandas as pd

try:
    from azure.ai.ml import MLClient
    from azure.ai.ml.entities import Model, Environment, ManagedOnlineEndpoint, ManagedOnlineDeployment
    from azure.identity import DefaultAzureCredential, ClientSecretCredential
    AZURE_ML_AVAILABLE = True
except ImportError:
    AZURE_ML_AVAILABLE = False
    print("Azure ML SDK not installed. Install with: pip install azure-ai-ml azure-identity")


class AzureMLWorkspace:
    """
    Azure Machine Learning Workspace client.
    
    Features:
        - Model registration
        - Experiment tracking
        - Model deployment
        - Endpoint management
    """
    
    def __init__(self, subscription_id: Optional[str] = None,
                 resource_group: Optional[str] = None,
                 workspace_name: Optional[str] = None,
                 tenant_id: Optional[str] = None,
                 client_id: Optional[str] = None,
                 client_secret: Optional[str] = None):
        """
        Initialize Azure ML Workspace client.
        
        Args:
            subscription_id: Azure subscription ID
            resource_group: Resource group name
            workspace_name: ML workspace name
            tenant_id: Azure AD tenant ID (for service principal auth)
            client_id: Service principal client ID
            client_secret: Service principal client secret
        """
        if not AZURE_ML_AVAILABLE:
            raise ImportError(
                "Azure ML SDK not installed. Run: pip install azure-ai-ml azure-identity"
            )
        
        # Get config from environment if not provided
        self.subscription_id = subscription_id or os.getenv('AZURE_SUBSCRIPTION_ID')
        self.resource_group = resource_group or os.getenv('AZURE_RESOURCE_GROUP')
        self.workspace_name = workspace_name or os.getenv('AZURE_ML_WORKSPACE_NAME')
        
        # Authentication
        tenant_id = tenant_id or os.getenv('AZURE_TENANT_ID')
        client_id = client_id or os.getenv('AZURE_CLIENT_ID')
        client_secret = client_secret or os.getenv('AZURE_CLIENT_SECRET')
        
        if all([tenant_id, client_id, client_secret]):
            # Service principal authentication
            self.credential = ClientSecretCredential(
                tenant_id=tenant_id,
                client_id=client_id,
                client_secret=client_secret
            )
        else:
            # Default credential (Azure CLI, managed identity, etc.)
            self.credential = DefaultAzureCredential()
        
        # Initialize ML client
        self.ml_client = MLClient(
            credential=self.credential,
            subscription_id=self.subscription_id,
            resource_group_name=self.resource_group,
            workspace_name=self.workspace_name
        )
        
        print(f"Connected to Azure ML Workspace: {self.workspace_name}")
    
    def register_model(self, model_path: str, model_name: str,
                       model_version: Optional[str] = None,
                       description: Optional[str] = None,
                       tags: Optional[Dict[str, str]] = None,
                       properties: Optional[Dict[str, str]] = None) -> Model:
        """
        Register a trained model in Azure ML.
        
        Args:
            model_path: Local path to model file or folder
            model_name: Name for the registered model
            model_version: Optional version string
            description: Model description
            tags: Model tags
            properties: Model properties (metrics, etc.)
            
        Returns:
            Registered Model object
        """
        model = Model(
            path=model_path,
            name=model_name,
            version=model_version,
            description=description or f"Churn prediction model registered at {datetime.now()}",
            tags=tags or {'project': 'churn-prediction', 'framework': 'xgboost'},
            properties=properties or {}
        )
        
        registered_model = self.ml_client.models.create_or_update(model)
        
        print(f"Registered model: {registered_model.name} v{registered_model.version}")
        return registered_model
    
    def get_model(self, model_name: str, 
                  version: Optional[str] = None) -> Optional[Model]:
        """
        Get a registered model.
        
        Args:
            model_name: Name of the model
            version: Specific version (latest if None)
            
        Returns:
            Model object or None
        """
        try:
            if version:
                return self.ml_client.models.get(name=model_name, version=version)
            else:
                # Get latest version
                models = list(self.ml_client.models.list(name=model_name))
                if models:
                    return models[0]
                return None
        except Exception as e:
            print(f"Error getting model: {e}")
            return None
    
    def list_models(self, name_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        List registered models.
        
        Args:
            name_filter: Optional name filter
            
        Returns:
            List of model info dictionaries
        """
        models = []
        
        if name_filter:
            model_list = self.ml_client.models.list(name=name_filter)
        else:
            model_list = self.ml_client.models.list()
        
        for model in model_list:
            models.append({
                'name': model.name,
                'version': model.version,
                'description': model.description,
                'tags': model.tags,
                'created_at': str(model.creation_context.created_at) if model.creation_context else None
            })
        
        return models
    
    def download_model(self, model_name: str, version: str,
                       download_path: str) -> str:
        """
        Download a registered model.
        
        Args:
            model_name: Name of the model
            version: Model version
            download_path: Local path to download to
            
        Returns:
            Downloaded file path
        """
        model = self.ml_client.models.get(name=model_name, version=version)
        
        self.ml_client.models.download(
            name=model_name,
            version=version,
            download_path=download_path
        )
        
        print(f"Downloaded model to: {download_path}")
        return download_path
    
    def create_online_endpoint(self, endpoint_name: str,
                               description: Optional[str] = None) -> ManagedOnlineEndpoint:
        """
        Create a managed online endpoint for model serving.
        
        Args:
            endpoint_name: Name of the endpoint
            description: Endpoint description
            
        Returns:
            Created endpoint
        """
        endpoint = ManagedOnlineEndpoint(
            name=endpoint_name,
            description=description or "Churn prediction endpoint",
            auth_mode="key",
            tags={'project': 'churn-prediction'}
        )
        
        created_endpoint = self.ml_client.online_endpoints.begin_create_or_update(
            endpoint
        ).result()
        
        print(f"Created endpoint: {created_endpoint.name}")
        return created_endpoint
    
    def deploy_model(self, endpoint_name: str, deployment_name: str,
                     model_name: str, model_version: str,
                     instance_type: str = "Standard_DS2_v2",
                     instance_count: int = 1) -> ManagedOnlineDeployment:
        """
        Deploy a model to an online endpoint.
        
        Args:
            endpoint_name: Target endpoint name
            deployment_name: Name for this deployment
            model_name: Registered model name
            model_version: Model version to deploy
            instance_type: VM type
            instance_count: Number of instances
            
        Returns:
            Deployment object
        """
        model = self.ml_client.models.get(name=model_name, version=model_version)
        
        deployment = ManagedOnlineDeployment(
            name=deployment_name,
            endpoint_name=endpoint_name,
            model=model,
            instance_type=instance_type,
            instance_count=instance_count
        )
        
        created_deployment = self.ml_client.online_deployments.begin_create_or_update(
            deployment
        ).result()
        
        # Set as default deployment
        endpoint = self.ml_client.online_endpoints.get(endpoint_name)
        endpoint.traffic = {deployment_name: 100}
        self.ml_client.online_endpoints.begin_create_or_update(endpoint).result()
        
        print(f"Deployed model to: {endpoint_name}/{deployment_name}")
        return created_deployment
    
    def invoke_endpoint(self, endpoint_name: str, 
                        data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Invoke an online endpoint for prediction.
        
        Args:
            endpoint_name: Name of the endpoint
            data: Input data for prediction
            
        Returns:
            Prediction response
        """
        response = self.ml_client.online_endpoints.invoke(
            endpoint_name=endpoint_name,
            request_file=None,
            deployment_name=None,
            input_data=json.dumps(data)
        )
        
        return json.loads(response)
    
    def log_metrics(self, run_name: str, metrics: Dict[str, float],
                    experiment_name: str = "churn-prediction") -> None:
        """
        Log metrics to an experiment run.
        
        Args:
            run_name: Name of the run
            metrics: Dictionary of metrics
            experiment_name: Name of the experiment
        """
        # Note: This requires MLflow integration
        try:
            import mlflow
            
            mlflow.set_tracking_uri(self.ml_client.workspaces.get().mlflow_tracking_uri)
            mlflow.set_experiment(experiment_name)
            
            with mlflow.start_run(run_name=run_name):
                for key, value in metrics.items():
                    mlflow.log_metric(key, value)
            
            print(f"Logged metrics to experiment: {experiment_name}")
        except ImportError:
            print("MLflow not installed. Install with: pip install mlflow")
        except Exception as e:
            print(f"Error logging metrics: {e}")
    
    def get_endpoint_info(self, endpoint_name: str) -> Dict[str, Any]:
        """
        Get information about an endpoint.
        
        Args:
            endpoint_name: Name of the endpoint
            
        Returns:
            Endpoint information
        """
        endpoint = self.ml_client.online_endpoints.get(endpoint_name)
        
        return {
            'name': endpoint.name,
            'scoring_uri': endpoint.scoring_uri,
            'status': endpoint.provisioning_state,
            'traffic': endpoint.traffic,
            'auth_mode': endpoint.auth_mode
        }


def get_ml_workspace() -> AzureMLWorkspace:
    """
    Get Azure ML Workspace client from environment variables.
    
    Required environment variables:
        AZURE_SUBSCRIPTION_ID
        AZURE_RESOURCE_GROUP
        AZURE_ML_WORKSPACE_NAME
        
    Optional (for service principal auth):
        AZURE_TENANT_ID
        AZURE_CLIENT_ID
        AZURE_CLIENT_SECRET
    """
    return AzureMLWorkspace()


if __name__ == "__main__":
    print("Azure ML Workspace Module")
    print("=" * 40)
    print("Required environment variables:")
    print("  AZURE_SUBSCRIPTION_ID")
    print("  AZURE_RESOURCE_GROUP")
    print("  AZURE_ML_WORKSPACE_NAME")
    print("\nOptional (service principal auth):")
    print("  AZURE_TENANT_ID")
    print("  AZURE_CLIENT_ID")
    print("  AZURE_CLIENT_SECRET")
